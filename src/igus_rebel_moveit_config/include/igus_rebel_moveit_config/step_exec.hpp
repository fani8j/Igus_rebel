// Pure (ROS/MoveIt-free) helpers for step-by-step execution of the retained H-cut plan
// (service ~/execute_next_planned_step of box_h_cut_executor) and for "replan from this pose".
//
// Granularity: ONE STEP = ONE MTC leaf stage that has a trajectory (transit, dwell, entry, cut,
// finish, lift, ...), together with the scene-only leaves (no trajectory: add carton, camera pole,
// contact allowance / restore) that precede it. A trailing scene-only leaf (the final restore of
// the contact allowance) is attached to the LAST step. So a scene change is always executed in the
// same order relative to the motions as in the full plan, and it is applied together with the step
// that follows it. A stage trajectory is never split: a contact stroke ("cut ...", "enter laterally
// ...") is one MTC trajectory and therefore one step. A leaf whose name is not in the closed table
// of plan_export.hpp, or a multi-DOF trajectory, makes the whole grouping fail (nothing is guessed).
#pragma once

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "igus_rebel_moveit_config/plan_export.hpp"

namespace step_exec
{

struct Leaf
{
  std::string name;        // MTC creator stage name
  bool has_trajectory{false};
  bool multi_dof{false};   // a multi-DOF trajectory is never executed in step mode
};

struct Step
{
  std::size_t first_leaf{0};       // first leaf of the group (leading scene-only leaves included)
  std::size_t last_leaf{0};        // last leaf of the group (inclusive)
  std::size_t trajectory_leaf{0};  // the leaf that carries the trajectory
  std::string stage_name;
  std::string kind;                // plan_export::kindName
};

inline bool groupSteps(const std::vector<Leaf> & leaves, std::vector<Step> & steps, std::string & error)
{
  steps.clear();
  constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
  std::size_t pending_first = kNone;
  for (std::size_t i = 0; i < leaves.size(); ++i) {
    const Leaf & leaf = leaves[i];
    if (leaf.multi_dof) {
      error = "stage '" + leaf.name + "' has a multi-DOF trajectory; step execution refuses it";
      return false;
    }
    if (!leaf.has_trajectory) {
      if (pending_first == kNone) pending_first = i;
      continue;
    }
    const auto kind = plan_export::classifyStageName(leaf.name);
    if (!kind) {
      error = "stage '" + leaf.name + "' has a trajectory but an unknown name (plan_export.hpp); "
        "step execution does not guess its kind";
      return false;
    }
    Step step;
    step.first_leaf = pending_first == kNone ? i : pending_first;
    step.last_leaf = i;
    step.trajectory_leaf = i;
    step.stage_name = leaf.name;
    step.kind = plan_export::kindName(*kind);
    steps.push_back(std::move(step));
    pending_first = kNone;
  }
  if (steps.empty()) {
    error = "the plan has no stage with a trajectory";
    return false;
  }
  if (pending_first != kNone) steps.back().last_leaf = leaves.size() - 1U;
  return true;
}

// ---- joint comparison -------------------------------------------------------------------------

// max |expected - measured| over the expected joints; nullopt when a joint is missing, sizes differ
// or a value is not finite (fail closed: the caller refuses).
inline std::optional<double> maxJointError(
  const std::vector<std::string> & expected_names, const std::vector<double> & expected,
  const std::vector<std::string> & measured_names, const std::vector<double> & measured)
{
  if (expected_names.size() != expected.size() || expected.empty() ||
      measured_names.size() != measured.size()) {
    return std::nullopt;
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < expected_names.size(); ++i) {
    std::optional<double> value;
    for (std::size_t j = 0; j < measured_names.size(); ++j) {
      if (measured_names[j] == expected_names[i]) {
        value = measured[j];
        break;
      }
    }
    if (!value || !std::isfinite(*value) || !std::isfinite(expected[i])) return std::nullopt;
    worst = std::max(worst, std::abs(expected[i] - *value));
  }
  return worst;
}

// "The robot already stands at this joint goal": every goal joint is present and finite in the
// measured state and within `tolerance_rad`. false on any doubt.
inline bool atJointGoal(
  const std::map<std::string, double> & goal, const std::vector<std::string> & measured_names,
  const std::vector<double> & measured, double tolerance_rad)
{
  if (goal.empty() || !(tolerance_rad >= 0.0) || !std::isfinite(tolerance_rad)) return false;
  std::vector<std::string> names;
  std::vector<double> values;
  for (const auto & [name, value] : goal) {
    names.push_back(name);
    values.push_back(value);
  }
  const auto error = maxJointError(names, values, measured_names, measured);
  return error && *error <= tolerance_rad;
}

// ---- tip versus carton box (replan guard) -----------------------------------------------------

// true when `point` lies inside the box (center, orientation `box_to_world`, full dimensions
// `dims`) inflated by `margin` on every side.
inline bool pointInsideBox(
  const Eigen::Vector3d & point, const Eigen::Vector3d & center, const Eigen::Quaterniond & box_to_world,
  const Eigen::Vector3d & dims, double margin)
{
  const Eigen::Vector3d local = box_to_world.conjugate() * (point - center);
  for (int axis = 0; axis < 3; ++axis) {
    if (std::abs(local[axis]) > 0.5 * dims[axis] + margin) return false;
  }
  return true;
}

// ---- plan digest (identification of the retained trajectories, not a security hash) ----------------
class Digest
{
public:
  void update(const void * data, std::size_t size)
  {
    const auto * bytes = static_cast<const unsigned char *>(data);
    for (std::size_t i = 0; i < size; ++i) {
      a_ = (a_ ^ bytes[i]) * 1099511628211ULL;
      b_ = (b_ ^ static_cast<unsigned char>(bytes[i] + 0x5bU)) * 0x100000001b3ULL * 31ULL + (b_ >> 29);
    }
  }
  void update(const std::string & text)
  {
    update(text.data(), text.size());
    const unsigned char sep = 0xff;
    update(&sep, 1);
  }
  void update(double value) { update(&value, sizeof(value)); }
  void update(std::uint64_t value) { update(&value, sizeof(value)); }
  std::string hex() const
  {
    static const char * digits = "0123456789abcdef";
    std::string out;
    for (const std::uint64_t word : {a_, b_}) {
      for (int shift = 60; shift >= 0; shift -= 4) out += digits[(word >> shift) & 0xFU];
    }
    return out;
  }

private:
  std::uint64_t a_{14695981039346656037ULL};
  std::uint64_t b_{0x9e3779b97f4a7c15ULL};
};

// ---- measured pose settled at the start of a step ----------------------------------------------
struct JointSample
{
  double t{0.0};                    // SOURCE time (message header stamp) [s]
  std::vector<std::string> names;
  std::vector<double> position;
  std::vector<double> velocity;     // must be present (same size as names)
};

// "" when the arm stands at (expected_names, expected) within tolerance_rad and is at rest: the newest sample
// is at most max_age_s old (source stamp vs now_t), the samples of the last settle_s seconds (at least 3, and
// the buffer reaches back settle_s) all contain every expected joint, are finite, within tolerance and have a
// finite velocity array with |v| < max_velocity. Anything else returns the reason (fail closed).
inline std::string settledRefusal(
  const std::deque<JointSample> & samples, double now_t, const std::vector<std::string> & expected_names,
  const std::vector<double> & expected, double tolerance_rad, double settle_s, double max_age_s,
  double max_velocity)
{
  if (samples.empty()) return "no joint states received";
  const double latest = samples.back().t;
  if (!(latest > 0.0) || !std::isfinite(latest)) return "joint states carry no valid header stamp";
  if (now_t - latest > max_age_s || now_t - latest < -1.0) return "joint states are not fresh (source stamp)";
  std::size_t used = 0;
  bool reaches_back = false;
  for (const auto & sample : samples) {
    if (sample.t < latest - settle_s) {
      reaches_back = true;
      continue;
    }
    ++used;
    const auto error = maxJointError(expected_names, expected, sample.names, sample.position);
    if (!error) return "a joint state misses an expected joint or has a non-finite value";
    if (*error > tolerance_rad) return "the measured joints are " + std::to_string(*error) + " rad from the step start";
    if (sample.velocity.size() != sample.names.size() || sample.velocity.empty()) {
      return "joint states carry no velocity array";
    }
    for (const double v : sample.velocity) {
      if (!std::isfinite(v) || std::abs(v) >= max_velocity) return "the arm is not at rest (joint velocity)";
    }
  }
  if (!reaches_back) return "not enough joint-state history to prove the arm settled";
  if (used < 3U) return "too few joint-state samples in the settle window";
  return "";
}

// ---- abort generation / send gate --------------------------------------------------------------
// The goal of a step is sent only through trySend(): under one lock it re-checks that no abort happened since
// `captured` (generation) and that execution is still enabled; abort() takes the same lock. So an abort
// either precedes the send (the send never happens) or follows it (the caller then cancels the goal).
class SendGate
{
public:
  std::uint64_t capture()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return generation_;
  }
  std::uint64_t abort()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return ++generation_;
  }
  template<typename F>
  bool trySend(std::uint64_t captured, bool execution_enabled, F && send, std::string & why)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (generation_ != captured) {
      why = "a stop was requested before the goal was sent";
      return false;
    }
    if (!execution_enabled) {
      why = "execution_enabled went false before the goal was sent";
      return false;
    }
    send();
    return true;
  }

private:
  std::mutex mutex_;
  std::uint64_t generation_{0};
};

// ---- state machine ----------------------------------------------------------------------------

// kUnresolved: a goal may have been sent / accepted and its cancellation or terminal result could not be
// confirmed: the arm may still be moving. Latched: every step, plan, replan and full execute is refused.
enum class Phase { kIdle, kRunning, kDone, kAborted, kUnresolved };

inline const char * phaseName(Phase phase)
{
  switch (phase) {
    case Phase::kIdle: return "idle";
    case Phase::kRunning: return "running";
    case Phase::kDone: return "done";
    case Phase::kAborted: return "aborted";
    case Phase::kUnresolved: return "unresolved";
  }
  return "unknown";
}

struct Executed
{
  std::size_t index{0};
  std::string stage;
  std::string kind;
  bool ok{false};
  std::string detail;
};

inline std::string jsonEscape(const std::string & text)
{
  std::string out;
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20U) {
          out += ' ';
        } else {
          out += c;
        }
    }
  }
  return out;
}

// The step state machine. prepare() stores the step list of a retained plan; `started()` becomes true at the first dispatch; from then on
// the full ~/execute_planned_h_cut is refused for that plan. The machine never leaves `kAborted`
// except through reset() (a new plan / clear_plan): after a stop, a controller abort or a failed
// step no further step of that plan can be dispatched.
class StepMachine
{
public:
  void reset()
  {
    if (phase_ == Phase::kUnresolved) return;     // the latch survives everything except a confirmed stop
    started_ = false;
    phase_ = Phase::kIdle;
    plan_id_ = 0;
    next_ = 0;
    steps_.clear();
    executed_.clear();
    message_.clear();
    digest_.clear();
    stop_confirmed_ = false;
  }

  void setSession(std::string session) { session_ = std::move(session); }
  const std::string & session() const { return session_; }
  const std::string & digest() const { return digest_; }
  bool stopConfirmed() const { return stop_confirmed_; }

  // The operator confirmed (session, digest, index): all three must match the machine right now.
  std::string requestRefusal(const std::string & session, const std::string & digest, std::uint64_t index) const
  {
    if (session != session_) return "the confirmation is for another executor session (executor restarted?)";
    if (digest.empty() || digest != digest_) return "the confirmation is for another plan (digest differs)";
    if (index != next_) return "the confirmation is for step " + std::to_string(index) + ", the next step is " + std::to_string(next_);
    return "";
  }

  bool started() const { return started_; }
  Phase phase() const { return phase_; }
  std::uint64_t planId() const { return plan_id_; }
  std::size_t next() const { return next_; }
  std::size_t total() const { return steps_.size(); }
  const std::vector<Step> & steps() const { return steps_; }
  const std::vector<Executed> & executed() const { return executed_; }
  const std::string & message() const { return message_; }

  // Prepares the step list of plan `plan_id` (called when the plan is retained; nothing dispatched yet).
  void prepare(std::uint64_t plan_id, std::vector<Step> steps, std::string digest = "")
  {
    if (phase_ == Phase::kUnresolved) return;
    digest_ = std::move(digest);
    stop_confirmed_ = false;
    started_ = false;
    phase_ = Phase::kIdle;
    plan_id_ = plan_id;
    next_ = 0;
    steps_ = std::move(steps);
    executed_.clear();
    message_.clear();
  }

  // "" when step `next()` of plan `plan_id` may be dispatched, otherwise the reason.
  std::string refusal(std::uint64_t plan_id) const
  {
    if (phase_ == Phase::kUnresolved) {
      return "UNRESOLVED MOTION: a step's goal may still be active (" + message_ +
        "); nothing is accepted until the arm is confirmed stopped";
    }
    if (steps_.empty()) return "no step list for the retained plan (not a full left_only plan)";
    if (plan_id != plan_id_) return "the retained plan is not the one the step list was made for";
    switch (phase_) {
      case Phase::kRunning: return "a step is still running";
      case Phase::kAborted:
        return "step execution was aborted (" + message_ +
          "); clear_plan and plan again (replan from the current pose)";
      case Phase::kDone: return "all steps of this plan have been executed";
      case Phase::kUnresolved: break;
      case Phase::kIdle: break;
    }
    if (next_ >= steps_.size()) return "no step left";
    return "";
  }

  // Only from kIdle with a step left; in any other phase this does nothing (an aborted / done machine
  // cannot be revived by a stray call).
  void dispatch()
  {
    if (phase_ != Phase::kIdle || next_ >= steps_.size()) return;
    started_ = true;
    phase_ = Phase::kRunning;
    message_.clear();
  }

  // Result of the running step. ok: next step becomes available (or the plan is done);
  // otherwise the machine is aborted for good.
  void complete(bool ok, const std::string & detail)
  {
    if (phase_ != Phase::kRunning) return;
    Executed record;
    record.index = next_;
    record.stage = steps_[next_].stage_name;
    record.kind = steps_[next_].kind;
    record.ok = ok;
    record.detail = detail;
    executed_.push_back(std::move(record));
    message_ = detail;
    if (!ok) {
      phase_ = Phase::kAborted;
      return;
    }
    ++next_;
    phase_ = next_ >= steps_.size() ? Phase::kDone : Phase::kIdle;
  }

  // Refuse any further step (stop requested, plan invalidated, ...). Harmless when not started.
  // The running step's goal may still be active and could not be confirmed finished/cancelled.
  void markUnresolved(const std::string & reason)
  {
    if (phase_ != Phase::kRunning) return;
    Executed record;
    record.index = next_;
    record.stage = steps_[next_].stage_name;
    record.kind = steps_[next_].kind;
    record.ok = false;
    record.detail = "UNRESOLVED: " + reason;
    executed_.push_back(std::move(record));
    phase_ = Phase::kUnresolved;
    message_ = reason;
    stop_confirmed_ = false;
  }

  // Terminal action result received AND fresh telemetry shows the arm at rest: the latch opens into `aborted`.
  void resolveUnresolved(const std::string & detail)
  {
    if (phase_ != Phase::kUnresolved) return;
    phase_ = Phase::kAborted;
    message_ = detail;
    stop_confirmed_ = true;
  }
  void confirmStop(const std::string & detail)
  {
    if (phase_ == Phase::kAborted) {
      stop_confirmed_ = true;
      message_ = detail;
    }
  }

  void abort(const std::string & reason)
  {
    if (!started_) return;
    if (phase_ == Phase::kDone || phase_ == Phase::kUnresolved) return;
    phase_ = Phase::kAborted;
    message_ = reason;
  }

  // JSON for the latched status topic.
  std::string statusJson(const std::string & snapshot_id, bool plan_present, const std::string & note) const
  {
    std::ostringstream out;
    out << "{\"session_id\":\"" << jsonEscape(session_) << "\",\"plan_digest\":\"" << jsonEscape(digest_)
        << "\",\"stop_confirmed\":" << (stop_confirmed_ ? "true" : "false") << ",\"plan_id\":" << plan_id_ << ",\"snapshot_id\":\"" << jsonEscape(snapshot_id) << "\""
        << ",\"plan_present\":" << (plan_present ? "true" : "false")
        << ",\"started\":" << (started_ ? "true" : "false")
        << ",\"state\":\"" << phaseName(phase_) << "\""
        << ",\"total_steps\":" << steps_.size();
    if (next_ < steps_.size() && phase_ != Phase::kAborted && phase_ != Phase::kUnresolved) {
      out << ",\"next_index\":" << next_ << ",\"next_stage\":\"" << jsonEscape(steps_[next_].stage_name)
          << "\",\"next_kind\":\"" << steps_[next_].kind << "\"";
    } else {
      out << ",\"next_index\":-1,\"next_stage\":\"\",\"next_kind\":\"\"";
    }
    out << ",\"executed\":[";
    for (std::size_t i = 0; i < executed_.size(); ++i) {
      const auto & e = executed_[i];
      out << (i ? "," : "") << "{\"index\":" << e.index << ",\"stage\":\"" << jsonEscape(e.stage)
          << "\",\"kind\":\"" << e.kind << "\",\"ok\":" << (e.ok ? "true" : "false")
          << ",\"detail\":\"" << jsonEscape(e.detail) << "\"}";
    }
    out << "],\"steps\":[";
    for (std::size_t i = 0; i < steps_.size(); ++i) {
      out << (i ? "," : "") << "{\"index\":" << i << ",\"stage\":\"" << jsonEscape(steps_[i].stage_name)
          << "\",\"kind\":\"" << steps_[i].kind << "\"}";
    }
    out << "],\"message\":\"" << jsonEscape(message_) << "\",\"note\":\"" << jsonEscape(note) << "\"}";
    return out.str();
  }

private:
  bool started_{false};
  Phase phase_{Phase::kIdle};
  std::uint64_t plan_id_{0};
  std::size_t next_{0};
  std::vector<Step> steps_;
  std::vector<Executed> executed_;
  std::string message_;
  std::string session_;
  std::string digest_;
  bool stop_confirmed_{false};
};

}  // namespace step_exec
