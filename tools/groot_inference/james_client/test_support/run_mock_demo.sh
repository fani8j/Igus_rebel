#!/usr/bin/env bash
# Isolated mock end-to-end demo of gr00t_real_infer.py (never touches the real robot's domain 11).
#   usage: DEMO_ROS_DOMAIN=145 ./run_mock_demo.sh OUTDIR
# Starts (each in its own session, PGID recorded in OUTDIR/*.pgid): mock single-arm bringup, fake hardware_state + 2 cameras,
# stub GR00T server (restarted per case). Cases: (a) default --image-fit refuses on 16:9, (b) --image-fit crop execute moves the
# arm and ends "done", (c) drives_disabled_mask=2 mid-run -> drive_fault, (d) j2 pushed above the floor -> j2_floor,
# (e) stub holds still -> stall. Everything is stopped by recorded PGID at the end.
OUT=${1:?usage: run_mock_demo.sh OUTDIR}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
DOMAIN=${DEMO_ROS_DOMAIN:-145}
[ "$DOMAIN" = "11" ] && { echo "refusing domain 11"; exit 2; }
export ROS_DOMAIN_ID=$DOMAIN ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash; source ~/igus_rebel_ros2/install/setup.bash
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/venvs/gr00t_client/bin/python}
PORT=${DEMO_PORT:-5599}
if [ -n "$(timeout 8 ros2 node list 2>/dev/null)" ]; then echo "domain $DOMAIN is not empty, pick another (DEMO_ROS_DOMAIN)"; exit 2; fi
PGIDS=()
start() {  # name cmd...
  local name=$1; shift
  rm -f "$OUT/$name.pgid"
  setsid bash -c 'echo $$ > "$0"; shift_name=$1; shift; exec nice -n 19 "$@"' "$OUT/$name.pgid" x "$@" > "$OUT/$name.log" 2>&1 &
  for _ in $(seq 50); do [ -s "$OUT/$name.pgid" ] && break; sleep 0.1; done
  PGIDS+=("$(cat "$OUT/$name.pgid")")
}
stop_last() {
  local pg=${PGIDS[-1]}; unset 'PGIDS[-1]'
  kill -INT -- "-$pg" 2>/dev/null; sleep 1; kill -TERM -- "-$pg" 2>/dev/null; sleep 0.5; kill -KILL -- "-$pg" 2>/dev/null
}
cleanup() { while [ ${#PGIDS[@]} -gt 0 ]; do stop_last; done; echo "cleanup done"; }
trap cleanup EXIT

start mock ros2 launch igus_rebel rebel.launch.py hardware_protocol:=mock_hardware
for _ in $(seq 60); do timeout 6 ros2 control list_hardware_components 2>/dev/null | grep -q "mock_components/GenericSystem" && break; sleep 1; done
timeout 8 ros2 control list_hardware_components | grep -E "plugin name|state:" | tee "$OUT/hardware_components.txt"
grep -q "mock_components/GenericSystem" "$OUT/hardware_components.txt" || { echo "NOT mock hardware, abort"; exit 3; }
echo '{}' > "$OUT/hw_ctrl.json"
start fake python3 "$HERE/test_support/fake_robot_io.py" --ctrl "$OUT/hw_ctrl.json"
sleep 3

COMMON=(--arm-prefix= --controller /rebel_arm_trajectory_controller/follow_joint_trajectory
        --head-topic /camera/color/image_raw/compressed --wrist-topic /arm_right/gripper_camera/image_raw/compressed
        --max-start-dev 0.1 --max-step-rad 0.05 --port "$PORT" --model-type segmented --goal-sequence LidFront)
EXEC=(--execute --i-understand-this-moves-the-real-robot --go-start --start-duration 3)

run_case() {  # name stubmode "stub args" "client args" feeder_cmd inject_cmd
  local name=$1 mode=$2 stubargs=$3 cargs=$4 feeder=$5 inject=${6:-}
  local d="$OUT/case_$name"; mkdir -p "$d"; echo '{}' > "$OUT/hw_ctrl.json"
  echo; echo "================ case $name (stub $mode $stubargs) ================"
  start stub "$PY" "$HERE/test_support/stub_server.py" --mode "$mode" --port "$PORT" $stubargs
  sleep 1.5
  python3 "$HERE/test_support/move_to_start.py" 3 0 0 0 0 0 0 >/dev/null 2>&1   # reset the mock arm to zeros between cases
  if [ -n "$inject" ]; then
    ( for _ in $(seq 600); do n=$(cat "$d"/*.jsonl 2>/dev/null | grep -c '"n"'); [ "${n:-0}" -ge 4 ] && break; sleep 0.1; done
      eval "$inject" ) &
    local inj=$!
  fi
  eval "$feeder" | nice -n 19 "$PY" "$HERE/gr00t_real_infer.py" "${COMMON[@]}" --log-dir "$d" $cargs > "$d/client.log" 2>&1
  echo "client exit code ${PIPESTATUS[1]}"
  [ -n "$inject" ] && { wait "$inj" 2>/dev/null; }
  tail -n 6 "$d/client.log" | cut -c1-260
  stop_last
}

# (a) default --image-fit refuses on the 16:9 cameras (dry run and execute), nothing moves
start stub "$PY" "$HERE/test_support/stub_server.py" --mode drift --port "$PORT"; sleep 1.5
echo "================ case a: default --image-fit refuses ================"
mkdir -p "$OUT/case_a"
"$PY" "$HERE/gr00t_real_infer.py" "${COMMON[@]}" --log-dir "$OUT/case_a" --speed-scale 0.25 --execute --i-understand-this-moves-the-real-robot </dev/null > "$OUT/case_a/client.log" 2>&1
echo "client exit code $?"; grep -E "STOP|end reason" "$OUT/case_a/client.log" | cut -c1-300; tail -n1 "$OUT"/case_a/*.jsonl | cut -c1-200
stop_last

# (b) --image-fit crop, short execute run: moves the arm, operator Enter ends the stage -> done
run_case b drift "--speed 0.2" "--image-fit crop --speed-scale 0.25 ${EXEC[*]}" '(sleep 6; echo; sleep 17; echo)'
# (c) drives_disabled_mask=2 injected after the 4th query -> cancel within ~0.1-0.5 s, drive_fault
T0FILE="$OUT/inject_time"
run_case c drift "--speed 0.2" "--image-fit crop --speed-scale 0.25 ${EXEC[*]}" '(sleep 6; echo)' \
  "date +%s.%N > $T0FILE; echo '{\"mask\": 2}' > $OUT/hw_ctrl.json"
# (d) stub pushes joint2 upwards -> j2_floor
run_case d j2up "--j2-speed 0.5" "--image-fit crop --speed-scale 0.5 ${EXEC[*]}" '(sleep 6; echo)'
# (e) stub holds still -> stall
run_case e static "" "--image-fit crop --speed-scale 0.25 ${EXEC[*]}" '(sleep 6; echo)'

echo; echo "================ summary ================"
"$PY" - "$OUT" <<'PYEOF'
import glob, json, sys
out = sys.argv[1]
for case in "bcde":
    fs = sorted(glob.glob(f"{out}/case_{case}/*.jsonl"))
    if not fs: print(case, "no log"); continue
    recs = [json.loads(l) for l in open(fs[0])]
    qs = [r for r in recs if "n" in r]
    end = [r for r in recs if "end" in r][-1]
    print(f"case {case}: queries={len(qs)} end={end['end']!r} detail={end['detail'][:110]!r}")
    if qs:
        print("   first q", [round(v, 3) for v in qs[0]["q"]], "last q", [round(v, 3) for v in qs[-1]["q"]],
              "| image_src", qs[0].get("image_src"), "| hw", qs[-1].get("hw"))
    if case == "c":
        t_set = float(open(f"{out}/inject_time").read())
        print(f"   fault injected at {t_set:.3f}, run ended at {end['t']:.3f}: latency {end['t'] - t_set:.3f} s")
PYEOF
ls "$OUT"/case_b/ | cat
